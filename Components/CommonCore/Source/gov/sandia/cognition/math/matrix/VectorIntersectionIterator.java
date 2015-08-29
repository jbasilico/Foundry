/*
 * File:            VectorIntersectionIterator.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.math.matrix;

import java.util.Iterator;
import java.util.NoSuchElementException;

/**
 * Implements an iterator that returns all entries that are non-zero in both
 * given vectors.
 * 
 * @author  Justin Basilico
 * @since   3.4.2
 */
public class VectorIntersectionIterator
    extends Object
    implements Iterator<TwoVectorEntry>
{
    
    /** The iterator for the first vector. */
    protected final Iterator<VectorEntry> firstIterator;
    
    /** The iterator for the second vector. */
    protected final Iterator<VectorEntry> secondIterator;
    
    /** The internal entry data structure. */
    protected TwoVectorEntry internalEntry;
    
    /** The current entry for the first iterator. */
    protected VectorEntry firstEntry;
    
    /** The current entry for the second iterator. */
    protected VectorEntry secondEntry;
    
    /**
     * Creates a new {@link VectorIntersectionIterator}.
     * 
     * @param   first
     *      The first vector.
     * @param   second 
     *      The second vector.
     */
    public VectorIntersectionIterator(
        final Vector first,
        final Vector second)
    {
        this.firstIterator = first.iterator();
        this.secondIterator = second.iterator();
        this.internalEntry = new DefaultTwoVectorEntry(first, second, -1);
        this.firstEntry = VectorUtil.nextNonZeroOrNull(this.firstIterator);
        this.secondEntry = VectorUtil.nextNonZeroOrNull(this.secondIterator);
    }
    

    @Override
    public boolean hasNext()
    {
        // Try to find the first matching non-zero index in the two. Advance
        // the lowest index until the match is found. If an iterator runs out,
        // its entry will be null.
        while (this.firstEntry != null && this.secondEntry != null)
        {
            final int firstIndex = this.firstEntry.getIndex();
            final int secondIndex = this.secondEntry.getIndex();
            
            if (firstIndex < secondIndex)
            {
                this.firstEntry = VectorUtil.nextNonZeroOrNull(this.firstIterator);
            }
            else if (firstIndex > secondIndex)
            {
                this.secondEntry = VectorUtil.nextNonZeroOrNull(this.secondIterator);
            }
            else
            {
                // Found a match.
                return true;
            }
        }
        
        // No match found.
        return false;
    }

    @Override
    public TwoVectorEntry next()
    {
        // We use hasNext to make sure we advance the entries to the right spot.
        if (this.hasNext())
        {
            // Update the state of the internal entry.
            this.internalEntry.setIndex(this.firstEntry.getIndex());
            
            // Advance the internal iterators beyond the current value so the
            // next call will start looking from there.
            this.firstEntry = VectorUtil.nextNonZeroOrNull(this.firstIterator);
            this.secondEntry = VectorUtil.nextNonZeroOrNull(this.secondIterator);
            
            return this.internalEntry;
        }
        else
        {
            // Index is set to -1 here to indicate the entry is now
            // bad.
            this.internalEntry.setIndex(-1);
            throw new NoSuchElementException();
        }
    }

    @Override
    public void remove()
    {
        if (this.internalEntry.getIndex() < 0)
        {
            // Indicates there is no more internal entries.
            throw new NoSuchElementException();
        }
        
        this.internalEntry.setFirstValue(0.0);
        this.internalEntry.setSecondValue(0.0);
    }
    
}
